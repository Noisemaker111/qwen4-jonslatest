// Deterministic OpenCode Browse (Playwright-style) Colab GPU runtime allocator.
//
// Usage:
//   1) Via colab/job.py (recommended — injects GPU, allocates, adopts, and logs run):
//        python colab/job.py allocate h100_gptq --gpu H100
//   2) Directly with OpenCode Browse (set state.gpu on tab or default H100):
//        browse execute --file colab/allocate_browser.js
//
// Parameters (read from injected globals or tab `state`):
//   - __TARGET_GPU__ / state.gpu        : GPU type ("H100", "A100", "L4", "G4", "T4", "TPU", "CPU")
//   - __HIGH_RAM__   / state.highRam    : boolean (default true for H100/A100/L4/G4)
//   - __NOTEBOOK_URL__/ state.notebookUrl: string (default "https://colab.research.google.com/#create=true")
//   - __CLOSE_TAB__  / state.closeTab   : boolean (default false)
//
// Rules: waits ONLY on real DOM/page conditions (never waitForTimeout/setTimeout), leaves
// timeouts at their defaults, and returns structured JSON distinguishing:
//   "allocated" | "capacity_unavailable" | "handoff_required" | "error".

const RAW_GPU = (typeof __TARGET_GPU__ !== 'undefined' && __TARGET_GPU__)
  ? String(__TARGET_GPU__)
  : (typeof state === 'object' && state && state.gpu ? String(state.gpu) : 'H100');
const TARGET_GPU = RAW_GPU.trim().toUpperCase();

const HIGH_RAM = (typeof __HIGH_RAM__ !== 'undefined' && __HIGH_RAM__ !== null)
  ? Boolean(__HIGH_RAM__)
  : (typeof state === 'object' && state && typeof state.highRam === 'boolean'
    ? state.highRam
    : ['H100', 'A100', 'L4', 'G4'].includes(TARGET_GPU));

const NOTEBOOK_URL = (typeof __NOTEBOOK_URL__ !== 'undefined' && __NOTEBOOK_URL__)
  ? String(__NOTEBOOK_URL__)
  : (typeof state === 'object' && state && state.notebookUrl
    ? String(state.notebookUrl)
    : 'https://colab.research.google.com/#create=true');

const CLOSE_TAB = (typeof __CLOSE_TAB__ !== 'undefined')
  ? Boolean(__CLOSE_TAB__)
  : Boolean(typeof state === 'object' && state && state.closeTab);

const GPU_MATCHERS = {
  H100: /\bH100\b/i,
  A100: /\bA100\b/i,
  L4: /\bL4\b/i,
  G4: /\bG4\b/i,
  T4: /\bT4\b/i,
  TPU: /\bTPU\b/i,
  CPU: /^CPU$/i,
};

const gpuRegex = GPU_MATCHERS[TARGET_GPU] || new RegExp(`\\b${TARGET_GPU.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i');

const result = {
  ok: false,
  status: 'error',
  requested_gpu: TARGET_GPU,
  high_ram: HIGH_RAM,
  detected_hardware: null,
  notebook_url: null,
  available_options: [],
  message: '',
};

const unwrapValue = async (val) => (val && typeof val.jsonValue === 'function' ? await val.jsonValue() : val);

try {
  let curUrl = '';
  try {
    curUrl = page.url() || '';
  } catch (_) {}
  const alreadyInColabNotebook =
    NOTEBOOK_URL === 'https://colab.research.google.com/#create=true' &&
    /^https:\/\/colab\.research\.google\.com\/(drive|notebook|github)\//i.test(curUrl);
  if (!alreadyInColabNotebook) {
    await page.goto(NOTEBOOK_URL, { waitUntil: 'domcontentloaded' });
  }

  // Wait for either the Colab workspace toolbar or a Google Sign-In redirect.
  const readyState = await unwrapValue(await page.waitForFunction(() => {
    const href = window.location.href || '';
    if (href.includes('accounts.google.com') || document.querySelector('input[type="email"], input[type="password"]')) {
      return 'signin';
    }
    if (document.querySelector('#runtime-menu-button') || document.querySelector('colab-connect-button')) {
      return 'colab';
    }
    return null;
  }));

  if (readyState === 'signin') {
    await handoff(`Sign in to Google Colab in Chrome so the ${TARGET_GPU} runtime allocator can continue.`);
    await page.waitForFunction(
      () => Boolean(document.querySelector('#runtime-menu-button') || document.querySelector('colab-connect-button'))
    );
  }

  // Open Runtime -> Change runtime type.
  const runtimeMenu = page.locator('#runtime-menu-button').first();
  await runtimeMenu.waitFor({ state: 'visible' });
  await runtimeMenu.click();

  const changeItem = page.getByRole('menuitem', { name: /Change runtime type/i }).first();
  await changeItem.waitFor({ state: 'visible' });
  await changeItem.click();

  // Wait for the Change runtime type dialog to render its hardware options (piercing Shadow DOM).
  await page.waitForFunction(() => {
    function walk(root, fn) {
      for (const el of root.querySelectorAll('*')) {
        if (fn(el)) return true;
        if (el.shadowRoot && walk(el.shadowRoot, fn)) return true;
      }
      return false;
    }
    const dlg = document.querySelector('md-dialog[open], [role="dialog"], [role="alertdialog"], mwc-dialog[open]');
    if (!dlg) return false;
    return walk(dlg, (el) => el.tagName === 'INPUT' && el.getAttribute('name') === 'accelerator');
  });

  // Inspect hardware accelerator options inside the dialog (piercing Shadow DOM).
  const inspection = await page.evaluate(({ targetGpu, targetReSrc }) => {
    const re = new RegExp(targetReSrc, 'i');
    const dlg = document.querySelector('md-dialog[open], [role="dialog"], [role="alertdialog"], mwc-dialog[open]')
      || document.querySelector('md-dialog, mwc-dialog');
    if (!dlg) return { found: false, options: [], reason: 'dialog_not_found' };

    const inputs = [];
    function collect(root) {
      for (const el of root.querySelectorAll('*')) {
        if (el.tagName === 'INPUT' && el.getAttribute('name') === 'accelerator') {
          inputs.push(el);
        }
        if (el.shadowRoot) collect(el.shadowRoot);
      }
    }
    collect(dlg);

    const options = [];
    let matchedIndex = -1;
    let matchedDisabled = false;
    let matchedValue = null;

    for (const el of inputs) {
      const label = (el.getAttribute('aria-label') || el.value || '').replace(/\s+/g, ' ').trim();
      const val = String(el.value || '');
      const disabled = Boolean(el.disabled || el.hasAttribute('disabled') || el.getAttribute('aria-disabled') === 'true');
      options.push({ text: label, value: val, disabled });
      const valMatches = (targetGpu === 'CPU' && val === '')
        || val.toUpperCase() === `GPU,${targetGpu}`
        || val.toUpperCase() === `TPU,${targetGpu}`;
      if (matchedIndex === -1 && (valMatches || re.test(label))) {
        matchedIndex = options.length - 1;
        matchedDisabled = disabled;
        matchedValue = val;
      }
    }
    return {
      found: matchedIndex !== -1,
      disabled: matchedDisabled,
      matchedText: matchedIndex !== -1 ? options[matchedIndex].text : null,
      matchedValue,
      options,
    };
  }, { targetGpu: TARGET_GPU, targetReSrc: gpuRegex.source });

  result.available_options = inspection.options || [];

  if (!inspection.found || inspection.disabled) {
    result.status = 'capacity_unavailable';
    result.notebook_url = page.url();
    result.message = !inspection.found
      ? `Requested GPU ${TARGET_GPU} is not listed in Colab's Change runtime type dialog.`
      : `Requested GPU ${TARGET_GPU} (${inspection.matchedText}) is currently disabled/unavailable in Colab.`;
    const cancelBtn = page.getByRole('button', { name: /^Cancel$/i }).first();
    if (await cancelBtn.count()) {
      await cancelBtn.click();
    }
    return result;
  }

  // Select the exact matched hardware accelerator radio and High-RAM switch inside Shadow DOM.
  const selection = await page.evaluate(({ matchedValue, matchedText, highRam }) => {
    const dlg = document.querySelector('md-dialog[open], [role="dialog"], [role="alertdialog"], mwc-dialog[open]')
      || document.querySelector('md-dialog, mwc-dialog');
    if (!dlg) return { ok: false, reason: 'dialog_not_found' };

    let radioEl = null;
    let highRamEl = null;
    function collect(root) {
      for (const el of root.querySelectorAll('*')) {
        if (el.tagName === 'INPUT' && el.getAttribute('name') === 'accelerator') {
          const val = String(el.value || '');
          const lbl = (el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
          if (!radioEl && (val === matchedValue || lbl === matchedText)) {
            radioEl = el;
          }
        }
        if (
          !highRamEl &&
          (el.getAttribute('role') === 'switch' || el.tagName === 'MD-SWITCH') &&
          /High-RAM/i.test(el.getAttribute('aria-label') || '')
        ) {
          highRamEl = el;
        }
        if (el.shadowRoot) collect(el.shadowRoot);
      }
    }
    collect(dlg);

    if (!radioEl) return { ok: false, reason: `radio_not_found:${matchedText}` };
    if (!radioEl.checked) {
      radioEl.click();
    }

    let highRamSet = null;
    if (highRam && highRamEl) {
      const disabled = Boolean(highRamEl.disabled || highRamEl.hasAttribute('disabled') || highRamEl.getAttribute('aria-disabled') === 'true');
      const checked = Boolean(highRamEl.checked || highRamEl.selected || highRamEl.getAttribute('aria-checked') === 'true');
      if (!disabled && !checked) {
        highRamEl.click();
      }
      highRamSet = !disabled;
    }
    return { ok: true, checked: Boolean(radioEl.checked), highRamSet };
  }, { matchedValue: inspection.matchedValue, matchedText: inspection.matchedText, highRam: HIGH_RAM });

  if (!selection.ok) {
    result.status = 'error';
    result.notebook_url = page.url();
    result.message = `Failed to select ${TARGET_GPU} option: ${selection.reason}`;
    return result;
  }

  // Save the runtime selection and wait for dialog dismissal.
  const saveBtn = page.getByRole('button', { name: /^Save$/i }).first();
  await saveBtn.waitFor({ state: 'visible' });
  await saveBtn.click();
  await page.waitForFunction(() => !document.querySelector('md-dialog[open], mwc-dialog[open]'));

  // Trigger Connect if the button is still offering Connect/Reconnect.
  const connectBtn = page.locator('colab-connect-button').first();
  await connectBtn.waitFor({ state: 'visible' });
  const connectInfo = await page.evaluate(() => {
    const cb = document.querySelector('colab-connect-button');
    if (!cb) return { text: '', hasMeter: false };
    function deepText(node) {
      let s = '';
      if (!node) return '';
      if (node.nodeType === 3) return node.textContent || '';
      if (node.shadowRoot) s += ' ' + deepText(node.shadowRoot);
      for (const c of node.childNodes || []) s += ' ' + deepText(c);
      return s.replace(/\s+/g, ' ').trim();
    }
    const text = deepText(cb);
    const hasMeter = /\bRAM\b/i.test(text) && /\bDisk\b/i.test(text);
    const isBusy = /\b(Connecting|Allocating|Initializing)\b/i.test(text);
    return { text, hasMeter, isBusy };
  });
  if (!connectInfo.hasMeter && !connectInfo.isBusy && /\b(Connect|Reconnect)\b/i.test(connectInfo.text)) {
    await connectBtn.click();
  }

  // Wait for a real terminal state: connected meters, capacity error banner/dialog, or auth/ToS/payment gate.
  const outcome = await unwrapValue(await page.waitForFunction(() => {
    function deepText(node) {
      let s = '';
      if (!node) return '';
      if (node.nodeType === 3) return node.textContent || '';
      if (node.shadowRoot) s += ' ' + deepText(node.shadowRoot);
      for (const c of node.childNodes || []) s += ' ' + deepText(c);
      return s.replace(/\s+/g, ' ').trim();
    }

    const capacityRe = /Cannot connect to GPU backend|usage limits|currently unavailable|unable to assign|No .*GPU.*available|GPU backend.*unavailable|exceeded your usage|cannot assign/i;
    const dialogs = Array.from(document.querySelectorAll('md-dialog[open], [role="dialog"], [role="alertdialog"], mwc-dialog[open], colab-dialog'));
    for (const d of dialogs) {
      const dt = deepText(d);
      if (!dt) continue;
      if (capacityRe.test(dt)) {
        return { kind: 'capacity_unavailable', detail: dt.slice(0, 400) };
      }
      // the account's concurrent-session cap: no GPU type will connect until a session stops
      if (/Too many sessions|too many active sessions/i.test(dt)) {
        return { kind: 'capacity_unavailable',
                 detail: 'session_limit: Colab has too many active sessions; stop an idle one (python colab/job.py status) first' };
      }
      if (/verify it.?s you|captcha|reCAPTCHA|purchase compute units|subscribe|Terms of Service|consent/i.test(dt)) {
        return { kind: 'handoff_required', detail: dt.slice(0, 400) };
      }
    }

    const cb = document.querySelector('colab-connect-button');
    if (cb) {
      const cbText = deepText(cb);
      const sbText = deepText(document.querySelector('colab-status-bar'));
      const hasMeter = (/\bRAM\b/i.test(cbText) && /\bDisk\b/i.test(cbText))
        || (/\bConnected\b/i.test(cbText) && !/\bConnect to a new runtime\b/i.test(cbText));
      if (hasMeter) {
        const title = sbText || cb.getAttribute('title') || cb.getAttribute('aria-label') || cbText;
        return { kind: 'allocated', detail: title.slice(0, 240) };
      }
    }

    const bodyText = (document.body && document.body.innerText) ? document.body.innerText : '';
    if (capacityRe.test(bodyText)) {
      return { kind: 'capacity_unavailable', detail: 'Capacity/usage limit notice visible on page.' };
    }
    return null;
  }));

  result.notebook_url = page.url();

  if (outcome.kind === 'allocated') {
    const hwMatch = (outcome.detail || '').match(/\b(H100|A100|L4|G4|T4|TPU|CPU)\b/i);
    result.ok = true;
    result.status = 'allocated';
    result.detected_hardware = hwMatch ? hwMatch[1].toUpperCase() : TARGET_GPU;
    result.message = `Colab runtime connected (${outcome.detail || result.detected_hardware}).`;
  } else if (outcome.kind === 'capacity_unavailable') {
    result.ok = false;
    result.status = 'capacity_unavailable';
    result.message = outcome.detail || `Colab ${TARGET_GPU} capacity unavailable.`;
  } else if (outcome.kind === 'handoff_required') {
    result.ok = false;
    result.status = 'handoff_required';
    result.message = outcome.detail || 'Interactive verification required in Chrome.';
  } else {
    result.ok = false;
    result.status = 'error';
    result.message = `Unexpected allocation state: ${JSON.stringify(outcome)}`;
  }
} catch (err) {
  result.ok = false;
  result.status = 'error';
  result.notebook_url = typeof page.url === 'function' ? page.url() : null;
  result.message = String(err && err.message ? err.message : err);
}

if (CLOSE_TAB && result.ok) {
  try {
    await page.close();
  } catch (_) {}
}

return result;
