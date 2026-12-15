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

const upload = document.querySelector('#upload');
if (upload) {
  const input = upload.querySelector('#books');
  const box = upload.querySelector('.drop');
  const pick = upload.querySelector('#pick');
  pick.onclick = () => input.click();
  input.onchange = () => {
    if (input.files.length) upload.requestSubmit();
  };
  box.ondragover = event => {
    event.preventDefault();
    box.classList.add('hover');
  };
  box.ondragleave = () => box.classList.remove('hover');
  box.ondrop = event => {
    event.preventDefault();
    box.classList.remove('hover');
    input.files = event.dataTransfer.files;
    input.onchange();
  };
  upload.onsubmit = () => {
    pick.disabled = true;
    pick.textContent = 'Adding…';
  };
  window.addEventListener('pageshow', () => {
    pick.disabled = false;
    pick.textContent = '＋  Choose files';
    input.value = '';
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

  function update() {
    const n = choices.filter(c => c.checked).length;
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
    if (busy || (engine.value === 'cloud' && (!ready || !consent.checked))) {
      event.preventDefault();
      return;
    }
    busy = true;
    if (event.submitter) event.submitter.textContent = 'Preparing…';
  };
  window.addEventListener('pageshow', () => {
    busy = false;
    engine.value = 'local';
    make.querySelector('[value=summary]').textContent = 'Summarize';
    make.querySelector('[value=book]').textContent = 'Create book';
    checkAccount();
  });
}
