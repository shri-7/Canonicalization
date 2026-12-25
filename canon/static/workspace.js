const theme = document.querySelector('#theme');
const root = document.documentElement;
function labelTheme() {
  const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
  theme.querySelector('span').textContent = next === 'light' ? 'Light mode' : 'Dark mode';
  theme.title = 'Switch to ' + next + ' mode';
  theme.setAttribute('aria-label', theme.title);
}
theme.onclick = () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('canon-theme', root.dataset.theme); } catch {}
  labelTheme();
};
labelTheme();

function showProgress(panel, stage, percent, detail) {
  panel.hidden = false;
  const bar = panel.querySelector('progress');
  bar.hidden = percent == null;
  if (!bar.hidden) bar.value = percent;
  panel.querySelector('[data-stage]').textContent = stage;
  panel.querySelector('[data-percent]').textContent = bar.hidden ? '' : percent + '%';
  if (detail !== undefined) panel.querySelector('[data-detail]').textContent = detail;
}

function watchProgress(panel, url, finish) {
  const reconnect = panel.querySelector('.reconnect');
  let failures = 0;
  async function check() {
    let job;
    try {
      const response = await fetch(url, {cache:'no-store', signal:AbortSignal.timeout(10000)});
      if (response.status === 404) return finish(null);
      if (!response.ok) throw Error();
      job = await response.json();
    } catch {
      reconnect.textContent = 'Unable to reach the app. Retrying automatically…';
      setTimeout(check, Math.min(8000, 1000 * ++failures));
      return;
    }
    failures = 0;
    reconnect.textContent = '';
    showProgress(panel, job.stage, job.state === 'failed' ? null : job.percent, job.detail);
    const history = panel.querySelector('[data-tasks]');
    if (history && job.tasks) {
      for (const task of job.tasks.slice(history.childElementCount)) {
        const row = document.createElement('div');
        row.className = 'row';
        const label = document.createElement('span');
        label.textContent = '✓ ' + task.name;
        const time = document.createElement('small');
        time.textContent = task.duration;
        row.append(label, time);
        history.append(row);
      }
    }
    if (['failed','ready'].includes(job.state)) return finish(job);
    setTimeout(check, document.hidden ? 2500 : 550);
  }
  check();
}

const upload = document.querySelector('#upload');
if (upload) {
  const input = upload.querySelector('#books');
  const box = upload.querySelector('.drop');
  const pick = upload.querySelector('#pick');
  const panel = document.querySelector('#import-progress');
  const params = new URLSearchParams(location.search);
  const busy = value => {
    pick.disabled = value;
    pick.textContent = value ? 'Adding…' : '＋  Choose files';
    upload.setAttribute('aria-busy', String(value));
  };
  function fail(message) {
    busy(false);
    input.value = '';
    history.replaceState(null, '', location.pathname);
    showProgress(panel, 'Import stopped', null, message);
  }
  function follow(token) {
    busy(true);
    const id = encodeURIComponent(token);
    history.replaceState(null, '', '?watch=' + id);
    watchProgress(panel, '?import=' + id, job => {
      if (!job) return fail('The import is no longer available. Refresh the library to check which books were saved.');
      location.replace('?finished=' + id);
    });
  }
  if (upload.dataset.active || params.has('watch')) follow(upload.dataset.active || params.get('watch'));
  else if (params.has('finished')) history.replaceState(null, '', location.pathname);
  pick.onclick = () => input.click();
  input.onchange = () => {
    if (input.files.length && !pick.disabled) upload.requestSubmit();
  };
  box.ondragover = event => {
    event.preventDefault();
    if (!pick.disabled) box.classList.add('hover');
  };
  box.ondragleave = () => box.classList.remove('hover');
  box.ondrop = event => {
    event.preventDefault();
    box.classList.remove('hover');
    if (pick.disabled) return;
    input.files = event.dataTransfer.files;
    input.onchange();
  };
  upload.onsubmit = event => {
    event.preventDefault();
    if (pick.disabled || !input.files.length) return;
    busy(true);
    panel.querySelector('[data-notices]').replaceChildren();
    const files = input.files.length;
    showProgress(panel, 'Uploading', 0, files + (files === 1 ? ' file' : ' files'));
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '?monitor=1');
    xhr.responseType = 'json';
    xhr.upload.onprogress = e => {
      if (e.lengthComputable && e.total) {
        const mb = bytes => (bytes / 1048576).toFixed(2);
        showProgress(panel, 'Uploading', Math.floor(e.loaded / e.total * 100),
          mb(e.loaded) + ' of ' + mb(e.total) + ' MB');
      }
    };
    xhr.upload.onload = () => showProgress(panel, 'Upload complete', 100, 'Starting document processing…');
    xhr.onload = () => {
      if (xhr.status === 202 && xhr.response?.id) {
        showProgress(panel, 'Processing books', 0, 'Waiting for the first file…');
        follow(xhr.response.id);
      } else if (xhr.status === 413) fail('Upload exceeded 100 MB. Try a smaller batch.');
      else if (xhr.status === 409) fail('Another import is running. Refresh to follow it, then add your files.');
      else fail('The app could not accept this upload. Try again.');
    };
    xhr.onerror = xhr.onabort = () => fail('Upload interrupted. Refresh to check the library before retrying.');
    xhr.send(new FormData(upload));
  };
  window.addEventListener('pageshow', event => {
    if (event.persisted && pick.disabled) location.reload();
  });
}
const make = document.querySelector('#make');
if (make) {
  const all = document.querySelector('#all');
  const choices = [...document.querySelectorAll('[name=source]')];
  const engine = make.querySelector('#engine');
  const remote = make.querySelector('#remote-options');
  const consent = make.querySelector('[name=consent]');
  const retry = make.querySelector('#retry');
  const status = make.querySelector('#connection');
  const buttons = make.querySelectorAll('[name=mode]');
  let ready = false;
  let requestId = 0;
  let busy = false;

  const length = make.querySelector('[name=length]');
  length.onchange = update;
  function update() {
    const selected = choices.filter(c => c.checked);
    const n = selected.length;
    const total = selected.reduce((sum, c) => sum + Number(c.dataset.pages), 0);
    const target = {third: Math.ceil(total / 3), research: Math.round(total * .4), half: Math.floor(total / 2)};
    const other = {brief: 'A short review with key ideas and prompts.', concise: 'Selected passages in source order.', full: 'All distinct material from your selection.'};
    make.querySelector('#page-target').textContent = !n ? 'Choose books to see an estimate.' :
      other[length.value] || (total < 12 ? 'Short documents use the quick review layout.' :
        total.toLocaleString() + ' source pages · Target about ' + target[length.value].toLocaleString() + ' pages. Actual length depends on available material.');
    make.querySelector('#unify').disabled = busy || !n;
    all.indeterminate = n > 0 && n < choices.length;
    all.checked = n === choices.length;
    make.querySelector('#selection').textContent = n + (n === 1 ? ' book' : ' books') + ' selected';
    const online = engine.value === 'cloud';
    remote.hidden = !online;
    consent.parentElement.hidden = !online || !ready;
    consent.required = online;
    buttons.forEach(button => {
      button.disabled = busy || !n || (online && (!ready || !consent.checked));
    });
  }

  async function checkAccount(refresh = false) {
    const id = ++requestId;
    ready = false;
    consent.checked = false;
    update();
    if (engine.value !== 'cloud') return;
    retry.hidden = false;
    retry.disabled = true;
    status.textContent = 'Checking cloud availability…';
    try {
      const response = await fetch(engine.dataset.url, {
        method: 'POST', body: new URLSearchParams({refresh: refresh ? 'yes' : 'no'})
      });
      if (!response.ok) throw Error();
      const result = await response.json();
      if (id !== requestId) return;
      ready = result.available === true;
      status.textContent = ready ? 'Cloud processing is ready.'
        : result.connected ? 'Your cloud allowance is used up. Choose This device to continue.'
        : 'Cloud processing is unavailable. Check your connection or choose This device.';
    } catch {
      if (id === requestId) status.textContent = 'Couldn’t reach the cloud service. Try again or choose This device.';
    } finally {
      if (id === requestId) {
        retry.hidden = ready;
        retry.disabled = false;
        update();
      }
    }
  }

  all.onchange = () => {
    choices.forEach(c => c.checked = all.checked);
    consent.checked = false;
    update();
  };
  choices.forEach(c => c.onchange = () => {
    consent.checked = false;
    update();
  });
  consent.onchange = update;
  engine.onchange = () => checkAccount();
  retry.onclick = () => checkAccount(true);
  make.onsubmit = event => {
    if (busy || (event.submitter?.id !== 'unify' && engine.value === 'cloud' && (!ready || !consent.checked))) {
      event.preventDefault();
      return;
    }
    busy = true;
    if (event.submitter) event.submitter.textContent = 'Preparing…';
  };
  window.addEventListener('pageshow', () => {
    busy = false;
    make.querySelector('#unify').textContent = 'Generate Unified Textbook';
    engine.value = 'local';
    make.querySelector('[value=summary]').textContent = 'Summarize';
    make.querySelector('[value=book]').textContent = 'Create book';
    checkAccount();
  });
}

const generation = document.querySelector('#book-progress');
if (generation) watchProgress(generation, '?status=1', () => location.reload());

const reader = document.querySelector('#pdf-reader');
if (reader) {
  const form = reader.querySelector('#page-form');
  const number = reader.querySelector('#page-number');
  const prev = reader.querySelector('#prev-page');
  const next = reader.querySelector('#next-page');
  const zoom = reader.querySelector('#zoom-page');
  const canvas = reader.querySelector('.pdf-canvas');
  const image = canvas.querySelector('img');
  const status = reader.querySelector('.preview-message');
  const retry = reader.querySelector('#retry-preview');
  let current = 0;
  let last = 0;
  let loading = false;

  async function showPage(page) {
    if (loading || !Number.isInteger(page) || page < 1 || (last && page > last)) return;
    loading = true;
    prev.disabled = next.disabled = number.disabled = true;
    retry.hidden = true;
    status.textContent = 'Loading page ' + page + '…';
    canvas.setAttribute('aria-busy', 'true');
    try {
      const response = await fetch('?preview=page&page=' + page, {signal:AbortSignal.timeout(30000)});
      if (!response.ok) throw Error();
      const count = Number(response.headers.get('X-Page-Count'));
      if (!Number.isInteger(count) || count < page) throw Error();
      const url = URL.createObjectURL(await response.blob());
      const buffer = new Image();
      buffer.src = url;
      try {
        await buffer.decode();
      } catch (error) {
        URL.revokeObjectURL(url);
        throw error;
      }
      if (image.src) URL.revokeObjectURL(image.src);
      image.src = url;
      image.hidden = false;
      zoom.disabled = false;
      current = page;
      last = count;
      number.max = last;
      image.alt = 'PDF page ' + page + ' of ' + last;
      reader.querySelector('#page-count').textContent = 'of ' + last;
      canvas.scrollTo(0,0);
      status.textContent = '';
    } catch {
      status.textContent = 'Couldn’t load page ' + page + '. Retry or choose Open PDF.';
      retry.hidden = false;
      retry.onclick = () => showPage(page);
    } finally {
      canvas.setAttribute('aria-busy', 'false');
      number.value = current || 1;
      number.disabled = !current;
      prev.disabled = current <= 1;
      next.disabled = current >= last;
      loading = false;
    }
  }
  prev.onclick = () => showPage(current - 1);
  next.onclick = () => showPage(current + 1);
  form.onsubmit = event => {
    event.preventDefault();
    if (number.valueAsNumber !== current) showPage(number.valueAsNumber);
  };
  number.onchange = () => {
    if (number.validity.valid && number.valueAsNumber !== current) showPage(number.valueAsNumber);
    else if (!number.validity.valid) number.reportValidity();
  };
  canvas.onkeydown = event => {
    if (canvas.classList.contains('zoomed')) return;
    if (event.key === 'ArrowLeft') prev.click();
    if (event.key === 'ArrowRight') next.click();
  };
  zoom.onclick = () => {
    const enlarged = canvas.classList.toggle('zoomed');
    zoom.textContent = enlarged ? 'Fit page' : 'Zoom in';
    zoom.setAttribute('aria-pressed', String(enlarged));
  };
  showPage(1);
}
