const theme = document.querySelector('#theme');
const root = document.documentElement;
function labelTheme() {
  const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
  theme.title = 'Switch to ' + next + ' mode';
  theme.setAttribute('aria-label', theme.title);
}
theme.onclick = () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('canon-theme', root.dataset.theme); } catch {}
  labelTheme();
};
labelTheme();

const chip = document.querySelector('#kaggle');
const retry = document.querySelector('#retry');
const gpu = document.querySelector('#gpu-test');
const option = document.querySelector('#engine option[value=kaggle]');
async function checkAccount(refresh = false) {
  const status = chip.querySelector('[role=status]');
  status.textContent = 'Checking Kaggle…';
  chip.dataset.connected = 'false';
  if (retry) retry.disabled = true;
  if (gpu) gpu.disabled = true;
  let result = {};
  try {
    const response = await fetch(chip.dataset.url, {
      method: 'POST', body: new URLSearchParams({refresh: refresh ? 'yes' : 'no'})
    });
    if (response.ok) result = await response.json();
  } catch {}
  const connected = Boolean(result.connected);
  const available = connected && parseFloat(result.remaining) > 0;
  chip.dataset.connected = String(connected);
  status.textContent = connected ? 'Kaggle · @' + result.username : 'Connect Kaggle';
  const quota = connected ? result.remaining + ' of ' + result.total + ' GPU time left' : '';
  chip.title = quota || 'Open Kaggle settings';
  if (option) {
    option.disabled = !available;
    option.textContent = available ? 'Kaggle' : connected ? 'GPU quota used' : 'Kaggle · Set up';
    if (!available && option.selected) {
      option.parentElement.value = 'local';
      option.parentElement.dispatchEvent(new Event('change'));
    }
  }
  if (retry) {
    retry.disabled = false;
    gpu.disabled = !available;
    document.querySelector('#quota').textContent = connected
      ? 'Connected as @' + result.username + ' · ' + quota
      : result.error || 'Open the app on localhost to verify your account.';
    document.querySelector('#setup').open = !connected;
  }
}
if (retry) retry.onclick = () => checkAccount(true);
if (gpu) gpu.form.onsubmit = () => {
  gpu.disabled = true;
  gpu.textContent = 'Submitting…';
};
window.addEventListener('pageshow', () => {
  if (gpu) gpu.textContent = 'Run private test';
  checkAccount();
});
