const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const dropPrompt = document.getElementById("dropPrompt");
const previewWrap = document.getElementById("previewWrap");
const previewImg = document.getElementById("previewImg");
const scanline = document.getElementById("scanline");
const analyzeBtn = document.getElementById("analyzeBtn");
const result = document.getElementById("result");
const errorBox = document.getElementById("errorBox");

let selectedFile = null;

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  selectedFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  dropPrompt.classList.add("hidden");
  previewWrap.classList.remove("hidden");
  analyzeBtn.disabled = false;
  result.classList.add("hidden");
  errorBox.classList.add("hidden");
}

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Analyzing…";
  scanline.classList.add("active");
  result.classList.add("hidden");
  errorBox.classList.add("hidden");

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Analysis failed.");
    }
    renderResult(data);
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  } finally {
    scanline.classList.remove("active");
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analyze image";
  }
});

function renderResult(data) {
  const verdictEl = document.getElementById("verdict");
  const confidenceEl = document.getElementById("confidence");
  const meterFill = document.getElementById("meterFill");
  const procTime = document.getElementById("procTime");
  const rawScore = document.getElementById("rawScore");
  const heatmapImg = document.getElementById("heatmapImg");

  const isForged = data.prediction === "Forged";
  verdictEl.textContent = isForged ? "⚠ Forged" : "✓ Authentic";
  verdictEl.className = "verdict " + (isForged ? "forged" : "authentic");
  confidenceEl.textContent = `${data.confidence}% confidence`;

  meterFill.style.width = `${data.confidence}%`;
  procTime.textContent = data.processing_time;
  rawScore.textContent = data.raw_score;

  if (data.heatmap) {
    heatmapImg.src = data.heatmap;
    heatmapImg.parentElement.classList.remove("hidden");
  } else {
    heatmapImg.parentElement.classList.add("hidden");
  }

  result.classList.remove("hidden");
}
