const state = {
  scanBlob: null,
  scanImg: null,
  regions: [],
  selectedRegionIdx: -1, // -1 = full image
  stream: null,
  inpBlob: null,
  inpStream: null,
  lastScanId: null,
};

// ---------- Tabs ----------
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "catalog") loadCatalog();
  });
});

// ---------- Health / Status ----------
async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    document.getElementById("prodCount").textContent = data.indexed_products;
    document.getElementById("statusBar").textContent =
      `${data.indexed_products} mã hàng • ${data.runtime.mode}`;
  } catch (e) {
    document.getElementById("statusBar").textContent = "Mất kết nối backend";
  }
}

// ---------- Camera (Scan Tab) ----------
const videoEl = document.getElementById("videoEl");
const cameraBox = document.getElementById("cameraBox");

document.getElementById("btnStartCam").addEventListener("click", async () => {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    });
    videoEl.srcObject = state.stream;
    cameraBox.classList.remove("hidden");
  } catch (err) {
    alert("Không mở được camera (trên điện thoại cần HTTPS hoặc localhost). Bạn vẫn có thể chọn ảnh từ thư viện.\n" + err.message);
  }
});

function stopScanCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  cameraBox.classList.add("hidden");
}

document.getElementById("btnStopCam").addEventListener("click", stopScanCamera);

document.getElementById("btnSnap").addEventListener("click", () => {
  const c = document.createElement("canvas");
  c.width = videoEl.videoWidth;
  c.height = videoEl.videoHeight;
  c.getContext("2d").drawImage(videoEl, 0, 0);
  c.toBlob((blob) => {
    stopScanCamera();
    loadScanImageBlob(blob);
  }, "image/jpeg", 0.92);
});

// File upload & Paste (Ctrl+V)
document.getElementById("scanFileInput").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) loadScanImageBlob(f);
});

window.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items || [];
  for (const it of items) {
    if (it.type.startsWith("image/")) {
      const f = it.getAsFile();
      if (f) loadScanImageBlob(f);
      break;
    }
  }
});

// ---------- Preview & Multi-Profile Region Selection ----------
const previewBox = document.getElementById("previewBox");
const previewCanvas = document.getElementById("previewCanvas");
const regionBar = document.getElementById("regionBar");
const regionButtons = document.getElementById("regionButtons");
const btnSearch = document.getElementById("btnSearch");

// Helper: resize & compress image in browser (max 1024px, JPEG ~80-150KB) for fast mobile upload
function compressImageBlob(blob, maxSide = 1024, quality = 0.84) {
  return new Promise((resolve) => {
    if (blob.name && blob.name.toLowerCase().endsWith(".emf")) {
      resolve(blob);
      return;
    }
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      let w = img.naturalWidth;
      let h = img.naturalHeight;
      if (Math.max(w, h) > maxSide) {
        const scale = maxSide / Math.max(w, h);
        w = Math.round(w * scale);
        h = Math.round(h * scale);
      }
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      c.getContext("2d").drawImage(img, 0, 0, w, h);
      c.toBlob(
        (out) => resolve(out || blob),
        "image/jpeg",
        quality
      );
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(blob);
    };
    img.src = url;
  });
}

async function loadScanImageBlob(rawBlob) {
  const blob = await compressImageBlob(rawBlob, 1024, 0.84);
  state.scanBlob = blob;
  state.regions = [];
  state.selectedRegionIdx = -1;
  btnSearch.disabled = false;

  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = async () => {
    state.scanImg = img;
    previewBox.classList.remove("hidden");
    drawPreview();

    // Auto-detect multiple profiles in image
    const fd = new FormData();
    fd.append("image", blob, "capture.jpg");
    try {
      const res = await fetch("/api/detect-regions", { method: "POST", body: fd });
      const data = await res.json();
      state.regions = data.regions || [];
      if (state.regions.length > 1) {
        state.selectedRegionIdx = 0;
        renderRegionButtons();
        regionBar.classList.remove("hidden");
      } else {
        regionBar.classList.add("hidden");
      }
      drawPreview();
    } catch (_) {
      regionBar.classList.add("hidden");
    }
  };
  img.src = url;
}

function renderRegionButtons() {
  regionButtons.innerHTML = "";
  state.regions.forEach((_, idx) => {
    const b = document.createElement("button");
    b.className = `btn btn-sm ${idx === state.selectedRegionIdx ? "btn-primary" : "btn-secondary"}`;
    b.textContent = `Mặt cắt #${idx + 1}`;
    b.onclick = () => {
      state.selectedRegionIdx = idx;
      renderRegionButtons();
      drawPreview();
    };
    regionButtons.appendChild(b);
  });
  const allBtn = document.createElement("button");
  allBtn.className = `btn btn-sm ${state.selectedRegionIdx === -1 ? "btn-primary" : "btn-secondary"}`;
  allBtn.textContent = "Toàn bộ ảnh";
  allBtn.onclick = () => {
    state.selectedRegionIdx = -1;
    renderRegionButtons();
    drawPreview();
  };
  regionButtons.appendChild(allBtn);
}

function drawPreview() {
  if (!state.scanImg) return;
  const img = state.scanImg;
  previewCanvas.width = img.naturalWidth;
  previewCanvas.height = img.naturalHeight;
  const ctx = previewCanvas.getContext("2d");
  ctx.drawImage(img, 0, 0);

  if (state.regions.length > 1) {
    state.regions.forEach((r, idx) => {
      const selected = idx === state.selectedRegionIdx;
      ctx.strokeStyle = selected ? "#22c55e" : "rgba(59,130,246,0.75)";
      ctx.lineWidth = selected ? Math.max(4, img.naturalWidth / 120) : Math.max(2, img.naturalWidth / 220);
      ctx.strokeRect(r.x + 2, r.y + 2, r.w - 4, r.h - 4);
      ctx.fillStyle = selected ? "#22c55e" : "#3b82f6";
      ctx.fillRect(r.x + 4, r.y + 4, 86, 26);
      ctx.fillStyle = "#fff";
      ctx.font = "bold 15px sans-serif";
      ctx.fillText(`#${idx + 1}`, r.x + 12, r.y + 22);
    });
  }
}

previewCanvas.addEventListener("click", (e) => {
  if (state.regions.length <= 1 || !state.scanImg) return;
  const rect = previewCanvas.getBoundingClientRect();
  const sx = previewCanvas.width / rect.width;
  const sy = previewCanvas.height / rect.height;
  const x = (e.clientX - rect.left) * sx;
  const y = (e.clientY - rect.top) * sy;
  const idx = state.regions.findIndex((r) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h);
  if (idx >= 0) {
    state.selectedRegionIdx = idx;
    renderRegionButtons();
    drawPreview();
  }
});

// ---------- Run Search ----------
btnSearch.addEventListener("click", async () => {
  if (!state.scanBlob) return;
  document.getElementById("resultEmpty").classList.add("hidden");
  document.getElementById("resultContent").classList.add("hidden");
  document.getElementById("resultLoading").classList.remove("hidden");

  const fd = new FormData();
  fd.append("image", state.scanBlob, state.scanBlob.name || "query.jpg");
  if (state.selectedRegionIdx >= 0 && state.regions[state.selectedRegionIdx]) {
    const r = state.regions[state.selectedRegionIdx];
    fd.append("crop_x", r.x);
    fd.append("crop_y", r.y);
    fd.append("crop_w", r.w);
    fd.append("crop_h", r.h);
  }
  const thick = document.getElementById("scanThickness").value.trim();
  if (thick) fd.append("thickness_mm", thick);
  const dims = document.getElementById("scanDims").value.trim();
  if (dims) fd.append("manual_dims", dims);
  fd.append("use_ocr", document.getElementById("scanUseOcr").checked ? "true" : "false");

  try {
    const res = await fetch("/api/scan", { method: "POST", body: fd });
    const rawText = await res.text();
    let data = null;
    try {
      data = JSON.parse(rawText);
    } catch (_) {
      throw new Error(
        res.status === 502 || res.status === 503
          ? "Server đang khởi động lại (HTTP " + res.status + "), hãy đợi 10 giây rồi bấm Tìm lại."
          : "Server trả về phản hồi không hợp lệ (HTTP " + res.status + ")."
      );
    }
    if (!res.ok) throw new Error(data.detail || "Lỗi xử lý");
    renderScanResults(data);
  } catch (err) {
    alert("Lỗi tra cứu: " + err.message);
  } finally {
    document.getElementById("resultLoading").classList.add("hidden");
  }
});

function renderScanResults(data) {
  state.lastScanId = data.scan_id;
  document.getElementById("resultContent").classList.remove("hidden");
  const latBadge = document.getElementById("latencyBadge");
  latBadge.textContent = `${data.latency_ms} ms`;
  latBadge.classList.remove("hidden");

  const banner = document.getElementById("confidenceBanner");
  banner.className = "confidence-banner";
  if (data.confidence_level === "high") {
    banner.classList.add("conf-high");
    banner.textContent = `✅ ĐỘ TIN CẬY CAO — Gợi ý hàng đầu: Mã ${data.candidates[0]?.code}`;
  } else if (data.confidence_level === "medium") {
    banner.classList.add("conf-medium");
    banner.textContent = "⚠️ CẦN XÁC NHẬN NHANH — Hãy đối chiếu ảnh chồng lớp Đỏ/Xanh bên dưới.";
  } else {
    banner.classList.add("conf-low");
    banner.textContent = data.message || "🔴 ĐỘ TIN CẬY THẤP — Ảnh mờ, góc lệch hoặc mã chưa có trong danh mục.";
  }

  const warnBox = document.getElementById("qualityWarnings");
  if (data.quality?.warnings?.length) {
    warnBox.innerHTML = data.quality.warnings.map((w) => `• ${w}`).join("<br/>");
    warnBox.classList.remove("hidden");
  } else {
    warnBox.classList.add("hidden");
  }

  document.getElementById("cleanMaskPreview").src = data.clean_mask_url + "?t=" + Date.now();
  document.getElementById("diagAspect").textContent = data.aspect_ratio;
  document.getElementById("diagOcr").textContent =
    data.ocr_numbers?.length ? data.ocr_numbers.join(", ") : "Không phát hiện số";

  const list = document.getElementById("candidatesList");
  list.innerHTML = "";

  (data.candidates || []).forEach((c) => {
    const pct = (c.final_score * 100).toFixed(1);
    const b = c.breakdown || {};
    const card = document.createElement("div");
    card.className = `cand-card ${c.rank === 1 ? "top1" : ""}`;
    card.innerHTML = `
      <div class="cand-top">
        <div>
          <span class="badge">#${c.rank}</span>
          <span class="cand-code">${c.code}</span>
          ${c.name ? `<span style="color:#cbd5e1;font-size:13px;margin-left:6px;">${c.name}</span>` : ""}
        </div>
        <div class="cand-score">${pct}%</div>
      </div>
      <div class="cand-specs">
        <span>📏 Chiều dày: <strong>${c.thickness_mm ?? "-"} mm</strong></span>
        <span>⚖️ Trọng lượng: <strong>${c.weight_kg_m ?? "-"} kg/m</strong></span>
        <span>🔢 Kích thước chuẩn: <strong>${c.dimensions?.length ? c.dimensions.join(", ") : "-"}</strong></span>
      </div>
      <div class="cand-images">
        <div class="cand-img-panel">
          <span>Bản vẽ chuẩn (${c.code})</span>
          <img src="${c.ref_image_url}" alt="${c.code}" />
        </div>
        <div class="cand-img-panel">
          <span>Chồng lớp đối chiếu (Đỏ/Xanh)</span>
          <img src="${c.overlay_url}" alt="Overlay" />
        </div>
      </div>
      <div class="cand-breakdown">
        Chi tiết điểm: Hình dạng ${(b.embedding * 100).toFixed(0)}% • Chamfer ${(b.chamfer * 100).toFixed(0)}% • IoU ${(b.soft_iou * 100).toFixed(0)}% • Tỷ lệ ${(b.aspect_ratio * 100).toFixed(0)}%${b.dimensions_ocr != null ? ` • OCR kích thước ${(b.dimensions_ocr * 100).toFixed(0)}%` : ""}
      </div>
      <div class="cand-actions">
        <button class="btn btn-sm btn-secondary" onclick="copyCode('${c.code}')">📋 Copy mã</button>
        <button class="btn btn-sm btn-success" onclick="sendFeedback('${c.code}', 'correct', this)">👍 Đúng mã này</button>
        <button class="btn btn-sm btn-danger" onclick="sendFeedback('${c.code}', 'wrong', this)">👎 Sai</button>
      </div>
    `;
    list.appendChild(card);
  });
}

window.copyCode = (code) => {
  navigator.clipboard?.writeText(code);
  alert(`Đã copy mã hàng: ${code}`);
};

window.sendFeedback = async (code, verdict, btn) => {
  if (!state.lastScanId) return;
  await fetch(`/api/scans/${state.lastScanId}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chosen_code: code, verdict }),
  });
  btn.textContent = verdict === "correct" ? "✅ Đã xác nhận" : "📝 Đã ghi nhận";
  btn.disabled = true;
};

// ---------- Tab 2: Single Product Input ----------
const inpVideoEl = document.getElementById("inpVideoEl");
const inpCamBox = document.getElementById("inpCamBox");
const inpPreviewImg = document.getElementById("inpPreviewImg");

document.getElementById("inpImageFile").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) {
    state.inpBlob = f;
    inpPreviewImg.src = URL.createObjectURL(f);
    inpPreviewImg.classList.remove("hidden");
  }
});

document.getElementById("btnInpCam").addEventListener("click", async () => {
  try {
    state.inpStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
    inpVideoEl.srcObject = state.inpStream;
    inpCamBox.classList.remove("hidden");
  } catch (err) {
    alert("Không mở được camera: " + err.message);
  }
});

function stopInpCam() {
  if (state.inpStream) {
    state.inpStream.getTracks().forEach((t) => t.stop());
    state.inpStream = null;
  }
  inpCamBox.classList.add("hidden");
}
document.getElementById("btnInpStopCam").addEventListener("click", stopInpCam);

document.getElementById("btnInpSnap").addEventListener("click", () => {
  const c = document.createElement("canvas");
  c.width = inpVideoEl.videoWidth;
  c.height = inpVideoEl.videoHeight;
  c.getContext("2d").drawImage(inpVideoEl, 0, 0);
  c.toBlob((blob) => {
    state.inpBlob = blob;
    inpPreviewImg.src = URL.createObjectURL(blob);
    inpPreviewImg.classList.remove("hidden");
    stopInpCam();
  }, "image/jpeg", 0.92);
});

document.getElementById("productForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = document.getElementById("inpMessage");
  if (!state.inpBlob) {
    msg.className = "alert error";
    msg.textContent = "Vui lòng chọn hoặc chụp ảnh mặt cắt.";
    msg.classList.remove("hidden");
    return;
  }

  const fd = new FormData();
  fd.append("code", document.getElementById("inpCode").value.trim());
  fd.append("name", document.getElementById("inpName").value.trim());
  fd.append("category", document.getElementById("inpCategory").value.trim());
  const thick = document.getElementById("inpThickness").value.trim();
  if (thick) fd.append("thickness_mm", thick);
  const weight = document.getElementById("inpWeight").value.trim();
  if (weight) fd.append("weight_kg_m", weight);
  const dims = document.getElementById("inpDims").value.trim();
  if (dims) fd.append("manual_dims", dims);
  const uploadBlob = await compressImageBlob(state.inpBlob, 1024, 0.86);
  fd.append("image", uploadBlob, state.inpBlob.name || "profile.jpg");

  msg.className = "alert";
  msg.textContent = "Đang tách nét, chạy OCR & lập chỉ mục 8 hướng...";
  msg.classList.remove("hidden");

  try {
    const res = await fetch("/api/products", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi lưu mã hàng");
    const p = data.product;
    let html = `✅ Đã lưu mã <strong>${p.code}</strong>! Kích thước OCR: ${p.dimensions?.join(", ") || "Không có"}.`;
    if (p.similar_warning) {
      html += `<br/>⚠️ ${p.similar_warning.message}`;
    }
    msg.className = "alert success";
    msg.innerHTML = html;
    refreshHealth();
  } catch (err) {
    msg.className = "alert error";
    msg.textContent = "Lỗi: " + err.message;
  }
});

// ---------- Batch Excel Import ----------
document.getElementById("excelFileInput").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const box = document.getElementById("excelResult");
  box.className = "alert";
  box.textContent = "Đang giải mã file Excel, tách ảnh EMF & chạy OCR kích thước...";
  box.classList.remove("hidden");

  const fd = new FormData();
  fd.append("file", f);
  try {
    const res = await fetch("/api/import-excel", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Import thất bại");
    box.className = "alert success";
    box.innerHTML = `✅ Đã nạp thành công <strong>${data.imported_count}</strong> mã hàng (bỏ qua ${data.skipped_count} dòng).`;
    refreshHealth();
  } catch (err) {
    box.className = "alert error";
    box.textContent = "Lỗi import: " + err.message;
  }
});

// ---------- Tab 3: Catalog ----------
async function loadCatalog(q = "") {
  const url = q ? `/api/products?q=${encodeURIComponent(q)}` : "/api/products";
  const res = await fetch(url);
  const data = await res.json();
  const grid = document.getElementById("catalogGrid");
  grid.innerHTML = "";
  if (!data.products.length) {
    grid.innerHTML = `<div class="empty-state">Chưa có mã hàng nào.</div>`;
    return;
  }
  data.products.forEach((p) => {
    const el = document.createElement("div");
    el.className = "prod-card";
    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="font-size:17px;color:#38bdf8;">${p.code}</strong>
        <button class="btn btn-sm btn-danger" onclick="delProduct('${p.code}')">Xóa</button>
      </div>
      <div class="prod-thumb-row">
        <img src="${p.ref_image_path}" alt="${p.code}" />
        <img src="${p.clean_mask_path}" class="mask-img" alt="Mask" />
      </div>
      <div style="font-size:12px;color:#cbd5e1;">
        Dày: <strong>${p.thickness_mm ?? "-"}</strong> mm • Nặng: <strong>${p.weight_kg_m ?? "-"}</strong> kg/m<br/>
        Kích thước: <strong>${p.dimensions?.length ? p.dimensions.join(", ") : "-"}</strong>
      </div>
    `;
    grid.appendChild(el);
  });
}

window.delProduct = async (code) => {
  if (!confirm(`Xóa mã hàng ${code}?`)) return;
  await fetch(`/api/products/${encodeURIComponent(code)}`, { method: "DELETE" });
  loadCatalog(document.getElementById("catalogSearch").value);
  refreshHealth();
};

document.getElementById("catalogSearch").addEventListener("input", (e) => loadCatalog(e.target.value));
document.getElementById("btnRefreshCatalog").addEventListener("click", () =>
  loadCatalog(document.getElementById("catalogSearch").value)
);

// Init
refreshHealth();
