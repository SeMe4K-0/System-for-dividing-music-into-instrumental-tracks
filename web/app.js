const STEMS = ["vocals", "drums", "bass", "other"];
const STEM_LABELS = {
  vocals: "Вокал",
  drums: "Барабаны",
  bass: "Бас",
  other: "Остальное",
};
const STEM_BADGES = {
  vocals: "VOC",
  drums: "DRM",
  bass: "BAS",
  other: "OTH",
};
const $ = (id) => document.getElementById(id);

let pickedFile = null;
let maxUploadMb = "?";

async function loadHealth() {
  try {
    const r = await fetch("/health");
    if (!r.ok) throw new Error(r.statusText);
    const j = await r.json();
    const items = [
      ["устройство", j.device],
      ["модель", j.model],
      ["загружена", j.model_loaded ? "да" : "нет", j.model_loaded ? "ok" : "fail"],
      ["лимит", j.max_upload_mb + " МБ"],
      ["таймаут", j.job_timeout_s + " с"],
    ];
    $("health").innerHTML = items
      .map(([k, v, cls]) => {
        const vClass = cls ? `v ${cls}` : "v";
        return `<span class="health-item"><span class="k">${k}:</span><span class="${vClass}">${v}</span></span>`;
      })
      .join("");
    $("health").classList.remove("error");
    maxUploadMb = j.max_upload_mb;
    if ($("maxmb")) $("maxmb").textContent = j.max_upload_mb;
  } catch (e) {
    $("health").innerHTML = `API недоступен: ${e.message}`;
    $("health").classList.add("error");
  }
}

function setFile(f) {
  if (!f) return;
  const ext = f.name.toLowerCase().split(".").pop();
  if (!["wav", "mp3"].includes(ext)) {
    setStatus(`Неподдерживаемый формат: .${ext}`, true);
    return;
  }
  pickedFile = f;
  $("hint").innerHTML = `<b>${f.name}</b> · ${(f.size / 1024 / 1024).toFixed(2)} МБ`;
  $("go").disabled = false;
  setStatus("Готово к разделению");
}

function setStatus(msg, isError = false) {
  const el = $("status");
  el.textContent = msg;
  el.className = "status-text" + (isError ? " error" : "");
}

function setStatusTitle(title) {
  $("status-title").textContent = title;
}

function showProgress(on) {
  $("progress").classList.toggle("active", on);
}

function reset() {
  pickedFile = null;
  $("file").value = "";
  $("hint").innerHTML = `WAV или MP3, до <b><span id="maxmb">${maxUploadMb}</span> МБ</b>`;
  $("go").disabled = true;
  $("results").classList.remove("active");
  $("reset").style.display = "none";
  $("stems").innerHTML = "";
  $("meta").innerHTML = "";
  showProgress(false);
  setStatus("");
}

function dropHandlers() {
  const drop = $("drop");
  const input = $("file");

  drop.addEventListener("click", (e) => {
    if (e.target !== input) input.click();
  });
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });

  ["dragenter", "dragover"].forEach((ev) =>
    drop.addEventListener(ev, (e) => {
      e.preventDefault();
      drop.classList.add("hover");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    drop.addEventListener(ev, (e) => {
      e.preventDefault();
      drop.classList.remove("hover");
    })
  );
  drop.addEventListener("drop", (e) => {
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });
  input.addEventListener("change", (e) => setFile(e.target.files[0]));
}

async function separateSync() {
  const fd = new FormData();
  fd.append("file", pickedFile);
  const url = "/separate?model=" + encodeURIComponent($("model").value);
  setStatusTitle("Разделение в процессе…");
  setStatus("Отправка файла на сервер…");
  const t0 = performance.now();
  const r = await fetch(url, { method: "POST", body: fd });
  if (!r.ok) {
    let msg = r.status + " " + r.statusText;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  setStatus("Загрузка результата…");
  const blob = await r.blob();
  const dt = ((performance.now() - t0) / 1000).toFixed(1);
  return {
    blob,
    meta: {
      cache: r.headers.get("X-Cache-Hit") === "true",
      duration_s: r.headers.get("X-Duration-S"),
      device: r.headers.get("X-Device"),
      model: r.headers.get("X-Model"),
      wall_s: dt,
    },
  };
}

async function separateAsync() {
  const fd = new FormData();
  fd.append("file", pickedFile);
  const url = "/separate/async?model=" + encodeURIComponent($("model").value);
  setStatusTitle("Постановка в очередь…");
  const r = await fetch(url, { method: "POST", body: fd });
  if (!r.ok) {
    let msg = r.status + " " + r.statusText;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  const { job_id } = await r.json();
  setStatusTitle("Задача в обработке");
  setStatus(`Ожидание результата (job ${job_id.slice(0, 8)}…)`);
  while (true) {
    await new Promise((res) => setTimeout(res, 1500));
    const sr = await fetch("/jobs/" + job_id);
    const j = await sr.json();
    const ru = { pending: "ожидание", running: "разделение", done: "готово", failed: "ошибка" }[j.status] || j.status;
    setStatus(`Статус: ${ru}`);
    if (j.status === "done") {
      const dl = await fetch(j.download_url);
      const blob = await dl.blob();
      return {
        blob,
        meta: {
          duration_s: j.duration_s,
          device: "(async)",
          model: j.model,
          cache: false,
          wall_s: j.duration_s,
        },
      };
    }
    if (j.status === "failed") throw new Error(j.error || "ошибка обработки");
  }
}

function renderMeta(meta) {
  const items = [
    ["устройство", meta.device || "—"],
    ["модель", meta.model || "—"],
    ["из кэша", meta.cache ? "да" : "нет"],
    ["время сервера", meta.duration_s != null ? meta.duration_s + " с" : "—"],
    ["общее время", meta.wall_s != null ? meta.wall_s + " с" : "—"],
  ];
  $("meta").innerHTML = items
    .map(([k, v]) => `<div class="meta-item"><div class="k">${k}</div><div class="v">${v}</div></div>`)
    .join("");
}

async function unzipAndRender(blob, meta) {
  const zipBuf = await blob.arrayBuffer();
  const entries = parseZipEntries(zipBuf);

  const downloadUrl = URL.createObjectURL(blob);
  $("download").href = downloadUrl;

  renderMeta(meta);

  const stemsDiv = $("stems");
  stemsDiv.innerHTML = "";
  for (const stem of STEMS) {
    const wavEntry = entries.find((e) => e.name === stem + ".wav");
    const pngEntry = entries.find((e) => e.name === "spectrograms/" + stem + ".png");
    if (!wavEntry) continue;

    const wavBlob = new Blob([wavEntry.data], { type: "audio/wav" });
    const wavUrl = URL.createObjectURL(wavBlob);

    const card = document.createElement("div");
    card.className = "stem";
    card.innerHTML = `
      <div class="stem-header">
        <div class="stem-name">
          <div class="stem-badge ${stem}">${STEM_BADGES[stem]}</div>
          <span>${STEM_LABELS[stem]}</span>
        </div>
      </div>
    `;
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.src = wavUrl;
    card.appendChild(audio);
    if (pngEntry) {
      const pngBlob = new Blob([pngEntry.data], { type: "image/png" });
      const img = document.createElement("img");
      img.src = URL.createObjectURL(pngBlob);
      img.alt = stem + " спектрограмма";
      card.appendChild(img);
    }
    stemsDiv.appendChild(card);
  }
  $("results").classList.add("active");
  $("reset").style.display = "inline-block";
}

// Минимальный парсер ZIP — обрабатывает только STORE-записи (без компрессии),
// именно так пишет сервер.
function parseZipEntries(buf) {
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  const entries = [];
  let eocd = -1;
  for (let i = buf.byteLength - 22; i >= Math.max(0, buf.byteLength - 65557); i--) {
    if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error("EOCD не найден в ZIP-архиве");
  const cdEntries = dv.getUint16(eocd + 10, true);
  const cdOffset = dv.getUint32(eocd + 16, true);
  let p = cdOffset;
  for (let n = 0; n < cdEntries; n++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error("неверная сигнатура CD");
    const compMethod = dv.getUint16(p + 10, true);
    const compSize = dv.getUint32(p + 20, true);
    const nameLen = dv.getUint16(p + 28, true);
    const extraLen = dv.getUint16(p + 30, true);
    const commentLen = dv.getUint16(p + 32, true);
    const localHeaderOffset = dv.getUint32(p + 42, true);
    const name = new TextDecoder().decode(u8.subarray(p + 46, p + 46 + nameLen));
    p += 46 + nameLen + extraLen + commentLen;

    const lh = localHeaderOffset;
    if (dv.getUint32(lh, true) !== 0x04034b50) throw new Error("неверная сигнатура LFH");
    const lhNameLen = dv.getUint16(lh + 26, true);
    const lhExtraLen = dv.getUint16(lh + 28, true);
    const dataStart = lh + 30 + lhNameLen + lhExtraLen;
    if (compMethod !== 0) throw new Error("поддерживается только STORE, метод " + compMethod);
    const data = u8.subarray(dataStart, dataStart + compSize);
    entries.push({ name, data });
  }
  return entries;
}

// Точка входа: вешаем обработчики на DOM, опрашиваем /health.

async function go() {
  if (!pickedFile) return;
  $("go").disabled = true;
  $("results").classList.remove("active");
  showProgress(true);
  setStatusTitle("Подготовка…");
  setStatus("Отправка файла на сервер…");
  try {
    const useAsync = $("async-mode").checked;
    const { blob, meta } = useAsync ? await separateAsync() : await separateSync();
    setStatusTitle("Готово");
    setStatus("Разделение завершено");
    showProgress(false);
    await unzipAndRender(blob, meta);
  } catch (e) {
    setStatusTitle("Ошибка");
    setStatus(e.message, true);
  } finally {
    $("go").disabled = !pickedFile;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  dropHandlers();
  $("go").addEventListener("click", go);
  $("reset").addEventListener("click", reset);
  loadHealth();
});
