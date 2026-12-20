const $ = (id) => document.getElementById(id);
let currentFile = null, stream = null, liveTimer = null, busy = false;

// ---- tab
function setTab(name) {
  const cam = name === 'camera';
  $('tab-upload').setAttribute('aria-selected', !cam);
  $('tab-camera').setAttribute('aria-selected', cam);
  $('pane-upload').hidden = cam;
  $('pane-camera').hidden = !cam;
  $('run').hidden = cam;
  if (!cam) stopCamera();
}
$('tab-upload').onclick = () => setTab('upload');
$('tab-camera').onclick = () => setTab('camera');

// ---- slider
$('conf').oninput = () => { $('conf-val').textContent = $('conf').value + '%'; };

// ---- upload
function pickFile(f) {
  if (!f) return;
  if (!/^image\/(jpeg|png)$/.test(f.type)) return showError('File harus berupa gambar JPG atau PNG.');
  currentFile = f;
  $('preview').src = URL.createObjectURL(f);
  $('preview').hidden = false;
  $('run').disabled = false;
  hideError();
}
$('file').onchange = (e) => pickFile(e.target.files[0]);
const drop = $('drop');
drop.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } };
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => pickFile(e.dataTransfer.files[0]));

// ---- kirim ke server
async function detect(formData) {
  if (busy) return;
  busy = true;
  formData.append('conf', ($('conf').value / 100).toString());
  try {
    const res = await fetch('/predict', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Terjadi kesalahan pada server.');
    render(data);
    hideError();
  } catch (err) {
    showError(err.message);
  } finally {
    busy = false;
  }
}
$('run').onclick = async () => {
  if (!currentFile) return;
  $('run').disabled = true; $('run').textContent = 'Mendeteksi...';
  const fd = new FormData(); fd.append('image', currentFile);
  await detect(fd);
  $('run').disabled = false; $('run').textContent = 'Deteksi objek';
};

// ---- kamera
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
    $('video').srcObject = stream;
    $('cam-snap').disabled = false; $('cam-live').disabled = false;
    $('cam-start').textContent = 'Matikan kamera';
  } catch {
    showError('Kamera tidak bisa diakses. Izinkan akses kamera di browser (butuh HTTPS atau localhost).');
  }
}
function stopCamera() {
  clearInterval(liveTimer); liveTimer = null; $('cam-live').checked = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; $('video').srcObject = null;
  $('cam-snap').disabled = true; $('cam-live').disabled = true;
  $('cam-start').textContent = 'Nyalakan kamera';
}
$('cam-start').onclick = () => stream ? stopCamera() : startCamera();
function snap() {
  const v = $('video');
  if (!v.videoWidth) return;
  const c = document.createElement('canvas');
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  const fd = new FormData(); fd.append('frame', c.toDataURL('image/jpeg', 0.85));
  return detect(fd);
}
$('cam-snap').onclick = snap;
$('cam-live').onchange = (e) => {
  clearInterval(liveTimer);
  if (e.target.checked) liveTimer = setInterval(snap, 700);
};

// ---- tampilkan hasil
function render(d) {
  $('empty').hidden = true; $('result').hidden = false;
  $('out').src = d.image;
  const n = d.detections.length;
  const parts = Object.entries(d.counts).map(([k, v]) => `${v} ${k}`).join(', ');
  $('summary').textContent = n ? `${n} objek terdeteksi (${parts}) dalam ${d.inference_ms} ms` : `Tidak ada objek terdeteksi (${d.inference_ms} ms). Coba turunkan batas keyakinan.`;
  const tb = $('rows'); tb.replaceChildren();
  d.detections.forEach((x, i) => {
    const tr = document.createElement('tr');
    const pct = Math.round(x.confidence * 100);
    tr.innerHTML = `<td>${i + 1}</td><td></td><td><span class="bar" style="width:${pct * 0.6}px"></span>${pct}%</td><td>${x.box.join(', ')}</td>`;
    tr.children[1].textContent = x.label;
    tb.appendChild(tr);
  });
}
function showError(m) { $('error').textContent = m; $('error').hidden = false; }
function hideError() { $('error').hidden = true; }
